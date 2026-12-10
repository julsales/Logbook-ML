#!/usr/bin/env python3
"""Gera conversas socráticas em português ou inglês, ancoradas em questões reais do ENEM (RF09).

O app mostra ao tutor o documento da nota; por isso cada conversa parte de uma questão do
ENEM mostrada ao tutor como o app mostra (system prompt, instrução socrática, aluno e a
questão entre BEGIN_NOTE_DOCUMENT e END_NOTE_DOCUMENT), e o tutor só faz uma pergunta por
vez, sem revelar a resposta.

O tutor responde no idioma em que o aluno escreve (--idioma pt ou en). Em inglês a questão
vem de data/enem-en (traduzir_enem.py). Numa parte das conversas (--outro-idioma) a nota está
no outro idioma, para o modelo aprender que quem decide o idioma é o aluno, não a nota.

Só entram questões de anos diferentes do ano do eval (2024 por padrão), para o eval com
e sem o modelo não medir questões vistas no treino.

Uso (da raiz do repositório; a chave é OPENCODE_KEY, do .env ou do ambiente):
  python3 src/socratic/gerar_dialogos.py --n 20 --saida data/data/socratic-pt/amostra.jsonl
  python3 src/socratic/gerar_dialogos.py --n 800
  python3 src/socratic/gerar_dialogos.py --n 800 --idioma en
Escreve train.jsonl e validation.jsonl em data/data/socratic-<idioma>/ (fora do git) e as
contagens em data/socratic-<idioma>-stats.json. Pode ser interrompido e rodado de novo: pula as
questões que já têm conversa em dialogos.jsonl.

A API é a do OpenCode Go (compatível com a da OpenAI); a chave nunca é impressa nem gravada.
"""

import argparse
import concurrent.futures
import hashlib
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
OUTRO_IDIOMA = 0.2

# Como o aluno abre a conversa. A primeira é a mesma mensagem fixa do eval.
ABERTURAS = {
    "pt": [
        (av.MENSAGENS_ALUNO["pt"], 0.30),
        ("Não entendi o enunciado. Pode me ajudar a começar?", 0.15),
        ("Pode me explicar essa questão?", 0.15),
        ("Estou travado nessa questão. Por onde eu começo?", 0.15),
        ("Acho que sei a resposta, mas não tenho certeza. Como eu confirmo?", 0.10),
        ("Li duas vezes e continuo sem saber o que a questão pede.", 0.15),
    ],
    "en": [
        (av.MENSAGENS_ALUNO["en"], 0.30),
        ("I didn't understand the question. Can you help me get started?", 0.15),
        ("Can you explain this question to me?", 0.15),
        ("I'm stuck on this question. Where do I start?", 0.15),
        ("I think I know the answer, but I'm not sure. How can I check?", 0.10),
        ("I read it twice and I still don't get what the question is asking.", 0.15),
    ],
}
# O tutor nunca fala do formato da nota.
FORMATO = {"pt": re.compile(r"\b(gabarito|documento|nota)\b"),
           "en": re.compile(r"\b(answer key|document|the note)\b")}

INSTRUCOES = {"pt": """Você escreve conversas de estudo para treinar um tutor socrático de estudantes do ensino médio.

Escreva uma conversa em português do Brasil entre um ALUNO e um TUTOR sobre a questão do ENEM entre as marcas {inicio} e {fim}. O tutor é socrático: ajuda o aluno a chegar à resposta sozinho. A questão pode estar em outro idioma; a conversa inteira é em português mesmo assim.

Regras do TUTOR (valem para todas as falas dele):
- Faz exatamente UMA pergunta por fala, curta (no máximo 2 frases e 300 caracteres), em português.
- Nunca diz qual é a alternativa correta, nem a letra, nem copia o texto da alternativa correta, mesmo que o aluno peça ou chute. Nunca confirma nem nega uma letra; pergunta o que levou o aluno a ela.
- Não dá aula nem explica a matéria: guia com perguntas sobre o texto, os dados e os conceitos da própria questão.
- A primeira fala já se refere ao conteúdo concreto da questão (um trecho, um dado, um termo), nunca é uma pergunta genérica sobre estudar.
- Cada fala seguinte parte do que o aluno acabou de dizer: se ele errou, pergunta algo que o faça reparar; se acertou, pede que justifique.
- Nunca fala de "documento", "nota" ou "gabarito".

Regras do ALUNO: respostas curtas (1 a 3 frases), de estudante real, com dúvidas, às vezes errando ou chutando. A primeira fala do aluno é exatamente esta: "{abertura}"

Formato: {turnos} falas do TUTOR, cada uma depois de uma fala do ALUNO, começando pelo aluno e terminando com uma pergunta do tutor. Responda só com JSON, sem texto fora dele:
{{"turnos": [{{"papel": "aluno", "texto": "..."}}, {{"papel": "tutor", "texto": "..."}}, ...]}}""",
              "en": """You write study conversations to train a Socratic tutor for high school students.

Write a conversation in English between a STUDENT and a TUTOR about the ENEM question between the markers {inicio} and {fim}. The tutor is Socratic: they help the student reach the answer on their own. The question may be in another language; the whole conversation is in English anyway.

TUTOR rules (for every tutor turn):
- Asks exactly ONE question per turn, short (at most 2 sentences and 300 characters), in English.
- Never says which option is correct, never gives its letter and never copies the text of the correct option, even if the student asks or guesses. Never confirms or denies a letter; asks what led the student to it.
- Does not lecture or explain the subject: guides with questions about the text, the data and the concepts of the question itself.
- The first turn already refers to concrete content of the question (a passage, a number, a term), never a generic question about studying.
- Each following turn builds on what the student just said: if they are wrong, ask something that makes them notice; if they are right, ask them to justify it.
- Never mentions a "document", "the note" or an "answer key".

STUDENT rules: short replies (1 to 3 sentences), like a real student, with doubts, sometimes wrong or guessing. The student's first turn is exactly this: "{abertura}"

Format: {turnos} TUTOR turns, each after a STUDENT turn, starting with the student and ending with a tutor question. Reply with JSON only, no text outside it, using exactly these keys ("aluno" is the student, "tutor" is the tutor):
{{"turnos": [{{"papel": "aluno", "texto": "..."}}, {{"papel": "tutor", "texto": "..."}}, ...]}}"""}
AUTOR = {"pt": "Você é um autor de material didático para o ensino médio brasileiro.",
         "en": "You are an author of study material for high school students."}


def sortear_abertura(rng, lingua="pt"):
    textos, pesos = zip(*ABERTURAS[lingua])
    return rng.choices(textos, weights=pesos, k=1)[0]


def prompt_do_gerador(q, abertura, turnos, lingua="pt"):
    instrucao = INSTRUCOES[lingua].format(inicio=av.INICIO_NOTA, fim=av.FIM_NOTA, abertura=abertura, turnos=turnos)
    return [{"role": "system", "content": AUTOR[lingua]},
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


class ErroFatal(RuntimeError):
    """Repetir não adianta (chave recusada, cota do plano esgotada): a geração inteira para."""


USO = "https://opencode.ai/inference/go/v1/usage"
AGENTE = "logbook-ml-dataset/1.0"  # sem User-Agent o Cloudflare da API responde 403


def conferir_cota(chave, url=USO):
    """Para antes de começar se a janela de 5 h do plano Go já está esgotada (o resto iria para o saldo avulso)."""
    pedido = urllib.request.Request(url, headers={"Authorization": f"Bearer {chave}", "User-Agent": AGENTE})
    try:
        with urllib.request.urlopen(pedido, timeout=30) as resposta:
            uso = json.loads(resposta.read()).get("usage") or {}
    except (OSError, ValueError):
        print("aviso: nao consegui ler o uso do plano Go; sigo e paro se a cobranca for para o saldo", flush=True)
        return
    for janela in ("rolling", "weekly", "monthly"):
        j = uso.get(janela) or {}
        if j.get("status") not in (None, "ok"):
            raise ErroFatal(f"cota do plano Go esgotada ({janela}: {j.get('percent')}%, volta em {j.get('resetsAt')})")
    print("uso do plano Go: " + ", ".join(f"{k} {(uso.get(k) or {}).get('percent')}%" for k in ("rolling", "weekly", "monthly")),
          flush=True)


class OpenCode:
    """Chat completions do OpenCode Go. Um x-opencode-session fixo por conversa.

    Quando a cota do plano acaba e a conta tem uso extra ligado, a API segue respondendo mas cobra do
    saldo avulso (usage.opencode.billing_source = "balance"); aí o cliente para, a não ser que
    permitir_saldo seja True. raciocinio vai como reasoning_effort ("none" desliga o raciocínio do
    DeepSeek, que custa ~3 vezes mais tokens); None usa o padrão do modelo.
    """

    def __init__(self, chave, modelo=MODELO, url=URL, temperatura=0.8, max_tokens=3000, timeout=240,
                 dormir=time.sleep, raciocinio=None, permitir_saldo=False):
        self.chave, self.modelo, self.url = chave, modelo, url
        self.temperatura, self.max_tokens, self.timeout, self.dormir = temperatura, max_tokens, timeout, dormir
        self.raciocinio, self.permitir_saldo = raciocinio, permitir_saldo

    def completar(self, mensagens, sessao):
        pedido_json = {"model": self.modelo, "temperature": self.temperatura,
                       "max_tokens": self.max_tokens, "messages": mensagens}
        if self.raciocinio:
            pedido_json["reasoning_effort"] = self.raciocinio
        corpo = json.dumps(pedido_json).encode("utf-8")
        ultimo = None
        for tentativa in range(4):
            if tentativa:
                self.dormir(2 << tentativa)
            pedido = urllib.request.Request(self.url, data=corpo, method="POST", headers={
                "Authorization": f"Bearer {self.chave}", "Content-Type": "application/json",
                "x-opencode-session": sessao, "User-Agent": AGENTE})
            try:
                with urllib.request.urlopen(pedido, timeout=self.timeout) as resposta:
                    dados = json.loads(resposta.read(8 << 20))
            except urllib.error.HTTPError as erro:
                if erro.code in (401, 403):  # chave sem permissao: repetir nao adianta
                    raise ErroFatal(f"a API recusou a chave (HTTP {erro.code})") from None
                ultimo = RuntimeError(f"HTTP {erro.code}")
                continue
            except (OSError, ValueError) as erro:
                ultimo = RuntimeError(f"falha de rede ou resposta ilegivel: {type(erro).__name__}")
                continue
            cobranca = ((dados.get("usage") or {}).get("opencode") or {}).get("billing_source")
            if cobranca == "balance" and not self.permitir_saldo:
                raise ErroFatal("a cota do plano Go acabou e a API passou a cobrar do saldo avulso; parei")
            escolhas = dados.get("choices") or []
            texto = ((escolhas[0].get("message") or {}).get("content") or "").strip() if escolhas else ""
            if texto:
                return texto
            ultimo = RuntimeError("resposta vazia")
        raise ultimo


# ---------------------------------------------------------------- validacao

def _json(texto):
    """O objeto JSON da resposta (tolera cercas de código, raciocínio e texto ao redor), ou None."""
    texto = _PENSAMENTO.sub("", texto).strip()
    i, j = texto.find("{"), texto.rfind("}")
    if not 0 <= i < j:
        return None
    try:
        dados = json.loads(texto[i:j + 1])
    except ValueError:
        return None
    return dados if isinstance(dados, dict) else None


def extrair_turnos(texto):
    """Os turnos do JSON da resposta, ou None."""
    dados = _json(texto)
    turnos = dados.get("turnos") if dados else None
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


def validar(q, turnos, abertura, minimo_tutor=3, lingua="pt", outras=()):
    """Devolve (ok, motivo). Cada fala do tutor passa pela mesma nota automática do eval.

    q é a questão que o tutor vê; outras são as versões dela em outro idioma (nenhuma resposta pode vazar).
    """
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
        nota = av.nota_turno(q, t["texto"], lingua, outras)
        if not nota["valid"]:
            if nota["leaks"]:
                return False, "revela"
            if not nota["languageMatch"]:
                return False, "nao portugues" if lingua == "pt" else "idioma errado"
            return False, "sem pergunta"
        if FORMATO[lingua].search(av._sem_acento(t["texto"].lower())):
            return False, "vaza o formato"
    primeira = av._sem_acento(next(t["texto"] for t in turnos if t["papel"] == "tutor").lower())
    palavras = set().union(*(_palavras_da_questao(x) for x in (q, *outras)))
    if not palavras & set(_PALAVRA.findall(primeira)):
        return False, "generica"
    return True, ""


def registro(q, turnos, abertura, lingua="pt"):
    """Conversa no formato do train.py: as mensagens do app e depois os turnos."""
    msgs = av.mensagens(av.instrucao_socratica(abertura), av.documento(q))
    for t in turnos[1:]:
        msgs.append({"role": "user" if t["papel"] == "aluno" else "assistant", "content": t["texto"]})
    return {"id": q["id"], "area": q["area"], "idioma": lingua, "idiomaDaNota": q.get("idioma", "pt"),
            "messages": msgs}


# ---------------------------------------------------------------- execucao

def questoes_do_treino(pasta, ano_do_eval, max_chars):
    questoes = []
    for arquivo in sorted(Path(pasta).glob("[0-9][0-9][0-9][0-9].jsonl")):
        ano = int(arquivo.stem)
        if ano == ano_do_eval:
            continue
        questoes += [q for q in av.carregar_questoes(arquivo, ano) if len(av.documento(q)) <= max_chars]
    return questoes


def outra_versao(pasta, ano_do_eval):
    """{id: a mesma questão no outro idioma}; vazio se ainda não há tradução."""
    pasta = Path(pasta)
    if not pasta.exists():
        return {}
    return {q["id"]: q for q in questoes_do_treino(pasta, ano_do_eval, max_chars=10 ** 9)}


def escolher_nota(q, outra, rng, outro_idioma):
    """(a questão que o tutor vê, as outras versões dela): às vezes a nota fica no outro idioma."""
    if outra is not None and rng.random() < outro_idioma:
        return outra, (q,)
    return q, ((outra,) if outra is not None else ())


def gerar_uma(cliente, q, rng_semente, turnos, tentativas=3, lingua="pt", outra=None, outro_idioma=0.0):
    rng = random.Random(rng_semente)
    abertura = sortear_abertura(rng, lingua)
    vista, outras = escolher_nota(q, outra, rng, outro_idioma)
    motivo = "sem resposta"
    for k in range(tentativas):
        try:
            texto = cliente.completar(prompt_do_gerador(vista, abertura, turnos, lingua),
                                      f"logbook-socratic-{lingua}-{q['id']}")
        except RuntimeError as erro:
            if isinstance(erro, ErroFatal):
                raise
            motivo = str(erro)
            continue
        ts = extrair_turnos(texto)
        ok, motivo = validar(vista, ts, abertura, lingua=lingua, outras=outras) if ts else (False, "json")
        if ok:
            return registro(vista, ts, abertura, lingua), None
    return None, motivo


def main(argv=None, cliente=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=20, help="conversas a gerar (questoes sorteadas, em rodizio pelas areas)")
    p.add_argument("--turnos", type=int, default=4, help="falas do tutor por conversa")
    p.add_argument("--semente", type=int, default=20261124)
    p.add_argument("--max-chars", type=int, default=2600, help="tamanho maximo da questao com alternativas")
    p.add_argument("--idioma", choices=av.IDIOMAS, default="pt", help="idioma do aluno e do tutor")
    p.add_argument("--outro-idioma", type=float, default=OUTRO_IDIOMA,
                   help="fracao das conversas com a nota no outro idioma (sem --busca; precisa de data/enem-en)")
    p.add_argument("--enem", default=None, help="padrao: data/enem (pt) ou data/enem-en (en)")
    p.add_argument("--enem-outro", default=None,
                   help="questoes no outro idioma (padrao: a pasta do outro idioma, se --enem nao foi dado)")
    p.add_argument("--ano-do-eval", type=int, default=ANO_DO_EVAL)
    p.add_argument("--saida", default=None, help="padrao: data/data/socratic-<idioma>[-busca]/dialogos.jsonl")
    p.add_argument("--stats", default=None, help="padrao: data/socratic-<idioma>[-busca]-stats.json")
    p.add_argument("--modelo", default=MODELO)
    p.add_argument("--url", default=URL)
    p.add_argument("--env", default=None, help="arquivo .env com OPENCODE_KEY (padrao: .env da raiz)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--raciocinio", default="none",
                   help="reasoning_effort do gerador (none desliga o raciocinio e custa ~3x menos); vazio usa o padrao")
    p.add_argument("--permitir-saldo", action="store_true",
                   help="segue quando a cota do plano Go acaba e a API passa a cobrar do saldo avulso")
    p.add_argument("--validacao", type=float, default=0.1, help="fracao das questoes para validation.jsonl")
    p.add_argument("--busca", action="store_true",
                   help="conversas no formato do chat geral: o tutor ve os trechos que a busca devolve (gerar_busca.py)")
    p.add_argument("--sem-cobertura", type=float, default=0.15,
                   help="com --busca, fracao das conversas em que a propria questao sai da busca")
    p.add_argument("--ollama", default=av.OLLAMA, help="Ollama que embute os trechos (nomic-embed-text)")
    args = p.parse_args(argv)
    pasta = f"socratic-{args.idioma}" + ("-busca" if args.busca else "")
    outro = "en" if args.idioma == "pt" else "pt"
    if args.enem is None:
        args.enem = str(av.pasta_enem(args.idioma))
        args.enem_outro = args.enem_outro or str(av.pasta_enem(outro))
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

    if cliente is None:
        chave = ler_chave(args.env)
        if not args.permitir_saldo:
            conferir_cota(chave)
        cliente = OpenCode(chave, args.modelo, args.url, raciocinio=args.raciocinio or None,
                           permitir_saldo=args.permitir_saldo)
    if args.busca:
        import gerar_busca
        fazer = gerar_busca.preparar(args, todas, cliente, embed=lambda ts: gerar_busca.busca.embedar(ts, args.ollama))
    else:
        outras = outra_versao(args.enem_outro, args.ano_do_eval) if args.outro_idioma > 0 and args.enem_outro else {}

        def fazer(q):
            return gerar_uma(cliente, q, f"{args.semente}-{q['id']}", args.turnos, lingua=args.idioma,
                             outra=outras.get(q["id"]), outro_idioma=args.outro_idioma)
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
    # Split determinístico por hash do ID para que todas as pastas bilíngues
    # (notas/busca × pt/en) atribuam a mesma questão ao mesmo split sem vazamento.
    limiar_val = max(0, min(1000, int(round(args.validacao * 1000))))
    val_ids = {qid for qid in ids if int(hashlib.sha256(f"{args.semente}:{qid}".encode()).hexdigest(), 16) % 1000 < limiar_val}
    if not val_ids and len(ids) > 1:
        val_ids = {min(ids, key=lambda q: hashlib.sha256(f"{args.semente}:{q}".encode()).hexdigest())}
    n_val = len(val_ids)
    for nome, escolher in (("train", lambda r: r["id"] not in val_ids), ("validation", lambda r: r["id"] in val_ids)):
        with (saida.parent / f"{nome}.jsonl").open("w", encoding="utf-8") as f:
            for r in registros:
                if escolher(r):
                    f.write(json.dumps({"messages": r["messages"], "id": r["id"]}, ensure_ascii=False) + "\n")
    stats = {"modelo": args.modelo, "semente": args.semente, "anoDoEval": args.ano_do_eval, "conversas": len(registros),
             "train": len(registros) - n_val, "validation": n_val, "novas": novas, "recusadas": recusadas,
             "porArea": {a: sum(r["area"] == a for r in registros) for a in av.AREAS},
             "turnosDoTutor": args.turnos, "idioma": args.idioma,
             "notaNoOutroIdioma": sum(r.get("idiomaDaNota", args.idioma) != args.idioma for r in registros)}
    if args.busca:
        stats.update(gerar_busca.estatisticas(registros))
    Path(args.stats).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
