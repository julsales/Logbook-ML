"""Preparo do SocraticChat (facat/Socratic) para o modelo socrático (RF09).

No SocraticChat, "Socratic" é o usuário simulado que faz as perguntas e o
assistente responde direto. O treino inverte os papéis: o modelo vê a conversa
até ali e aprende a gerar a próxima pergunta do lado socrático.

Só biblioteca padrão aqui, para os testes rodarem sem GPU nem download.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

# Mesma instrução do modo socrático do app (stylePrefixSocratic em
# internal/chat/modes.go do Logbook), para o modelo treinar com o que vai ver em uso.
SYSTEM_PROMPT = "Ask one Socratic question at a time based on the note document. Do not lecture."

# Nomes de papel aceitos nos formatos mais comuns (ShareGPT e "messages").
SOCRATIC_ROLES = {"human", "user", "socratic"}
ANSWER_ROLES = {"gpt", "assistant", "chatgpt", "bot"}


@dataclass(frozen=True)
class Filters:
    min_socratic_turns: int = 2      # pelo menos duas perguntas na conversa
    min_question_chars: int = 15
    max_question_chars: int = 600
    max_answer_chars: int = 4000
    require_question_mark: bool = True


def turns_of(record: dict[str, Any]) -> Optional[list[tuple[str, str]]]:
    """Normaliza um registro em [(papel, texto)], com papel "socratic" ou
    "answer". Devolve None se o formato não for reconhecido."""
    raw = None
    for key in ("conversations", "conversation", "messages", "dialog", "turns"):
        if isinstance(record.get(key), list):
            raw = record[key]
            break
    if raw is None:
        return None
    turns = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        role = str(item.get("from", item.get("role", ""))).strip().lower()
        text = item.get("value", item.get("content", item.get("text")))
        if not isinstance(text, str):
            return None
        if role in SOCRATIC_ROLES:
            turns.append(("socratic", text.strip()))
        elif role in ANSWER_ROLES:
            turns.append(("answer", text.strip()))
        elif role == "system":
            continue
        else:
            return None
    return turns


def _is_question(text: str) -> bool:
    return text.rstrip().endswith("?") or "?" in text[-80:]


def keep(turns: list[tuple[str, str]], f: Filters = Filters()) -> bool:
    """Filtros de qualidade: alternância socrático/resposta começando pelo
    socrático, perguntas de tamanho razoável e que de fato perguntam."""
    if not turns or turns[0][0] != "socratic":
        return False
    for i, (role, text) in enumerate(turns):
        if role != ("socratic" if i % 2 == 0 else "answer") or not text:
            return False
        if role == "answer" and len(text) > f.max_answer_chars:
            return False
    questions = [t for r, t in turns if r == "socratic"]
    if len(questions) < f.min_socratic_turns:
        return False
    for q in questions:
        if not (f.min_question_chars <= len(q) <= f.max_question_chars):
            return False
        if f.require_question_mark and not _is_question(q):
            return False
    return True


def conversation_id(turns: list[tuple[str, str]]) -> str:
    """Id estável pelo conteúdo, usado para deduplicar e para o split."""
    h = hashlib.sha256()
    for role, text in turns:
        h.update(role.encode())
        h.update(b"\x00")
        h.update(re.sub(r"\s+", " ", text).encode())
        h.update(b"\x01")
    return h.hexdigest()[:16]


def invert(turns: list[tuple[str, str]], system: str = SYSTEM_PROMPT) -> dict[str, Any]:
    """Conversa no formato de chat do treino, com os papéis trocados: as
    respostas do assistente original viram falas do aluno (user) e as
    perguntas do socrático viram as falas do tutor (assistant), que são o alvo.

    A primeira pergunta socrática não tem fala anterior do aluno; ela fica como
    abertura do tutor depois de um pedido curto do aluno, para manter a
    alternância user/assistant que o template do Qwen espera."""
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": "Vamos estudar este conteúdo."}]
    for role, text in turns:
        messages.append({"role": "assistant" if role == "socratic" else "user", "content": text})
    # O treino termina numa pergunta do tutor; uma resposta final sem pergunta depois é descartada.
    while messages[-1]["role"] != "assistant":
        messages.pop()
    return {"messages": messages}


def split_of(conv_id: str, seed: int, ratios=(0.90, 0.05, 0.05)) -> str:
    """Split por conversa, determinístico pela semente: a mesma conversa cai
    sempre no mesmo lado, e nada vaza entre treino, validação e teste."""
    x = int(hashlib.sha256(f"{seed}:{conv_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if x < ratios[0]:
        return "train"
    if x < ratios[0] + ratios[1]:
        return "validation"
    return "test"


def prepare(records: Iterable[dict[str, Any]], seed: int, f: Filters = Filters()):
    """Devolve (exemplos por split, estatísticas). Cada exemplo carrega o id da conversa."""
    out = {"train": [], "validation": [], "test": []}
    stats = {"records": 0, "unrecognized": 0, "filtered_out": 0, "duplicates": 0, "kept": 0}
    seen = set()
    for record in records:
        stats["records"] += 1
        turns = turns_of(record)
        if turns is None:
            stats["unrecognized"] += 1
            continue
        if not keep(turns, f):
            stats["filtered_out"] += 1
            continue
        cid = conversation_id(turns)
        if cid in seen:
            stats["duplicates"] += 1
            continue
        seen.add(cid)
        example = invert(turns)
        example["id"] = cid
        out[split_of(cid, seed)].append(example)
        stats["kept"] += 1
    stats.update({k: len(v) for k, v in out.items()})
    return out, stats


def plausibility_sample(examples: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, str]]:
    """Sorteia n perguntas do tutor (uma por conversa) para a checagem humana
    de plausibilidade, com a fala anterior do aluno como contexto."""
    rng = random.Random(seed)
    pool = sorted(examples, key=lambda e: e["id"])
    rng.shuffle(pool)
    rows = []
    for ex in pool[:n]:
        msgs = ex["messages"]
        idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and i > 2]
        i = rng.choice(idx) if idx else max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        rows.append({"id": ex["id"], "contexto_aluno": msgs[i - 1]["content"], "pergunta_tutor": msgs[i]["content"],
                     "plausivel": ""})
    return rows


def fingerprint(path):
    """SHA-256 do arquivo: liga a planilha de plausibilidade aos dados que ela avaliou."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sheet_fingerprint_path(sheet):
    return str(sheet) + ".sha256"
