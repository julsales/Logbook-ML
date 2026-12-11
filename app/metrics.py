"""Lê os relatórios do treino e do Logbook (cmd/logbook-ml) e monta as métricas prometidas em
docs/specs/ml-track.md (Logbook), cada uma com meta e situação.

Sem dependências além da biblioteca padrão, para ser testável sem o Streamlit.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

OK = "atingiu"
FAIL = "não atingiu"
INFO = "informativo"
MISSING = "sem dados"


@dataclass
class Metric:
    section: str
    name: str
    value: Optional[str]
    target: str
    status: str
    source: str
    note: str = ""


@dataclass
class Board:
    metrics: list[Metric] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


def _load_json(path: Path, errors: list[str]) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"{path.name}: não consegui ler ({exc})")
        return None


def _load_jsonl(path: Path, errors: list[str]) -> Optional[list[dict]]:
    if not path.is_file():
        return None
    rows = []
    try:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError) as exc:
        errors.append(f"{path.name}: linha inválida ({exc})")
        return None
    return rows


def _load_csv(path: Path, errors: list[str]) -> Optional[list[dict]]:
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except (OSError, csv.Error) as exc:
        errors.append(f"{path.name}: não consegui ler ({exc})")
        return None


def pct(x: Optional[float]) -> Optional[str]:
    return None if x is None else f"{100 * x:.1f}%"


def num(x: Optional[float], digits: int = 2) -> Optional[str]:
    return None if x is None else f"{x:.{digits}f}"


def seconds(x: Optional[float]) -> Optional[str]:
    return None if x is None else f"{x:.1f} s"


def _status(ok: Optional[bool]) -> str:
    if ok is None:
        return MISSING
    return OK if ok else FAIL


def _data_kind(real: Optional[bool]) -> str:
    if real is None:
        return ""
    return "dados reais" if real else "dados sintéticos"


class _Builder:
    def __init__(self, root: Path):
        self.root = root
        self.board = Board()

    def add(self, section, name, value, target, ok, source, note=""):
        status = _status(ok) if value is not None else MISSING
        if ok == INFO and value is not None:
            status = INFO
        self.board.metrics.append(Metric(section, name, value, target, status, source, note))

    def json(self, rel: str):
        return _load_json(self.root / rel, self.board.errors)


# O que o relatório diz sobre a origem dos itens relevantes (relevance_basis).
ORIGEM_RAG = {
    "derived-from-source": "consultas geradas a partir da fonte",
    "mixed": "consultas em parte geradas a partir da fonte",
}


def _rag(b: _Builder):
    s, src = "RAG", "rag-report.json"
    r = b.json(src) or {}
    enem, chat, human = r.get("enem") or {}, r.get("general_chat") or {}, r.get("human") or {}
    note = " · ".join(filter(None, (f"corpus {r['corpus_kind']}" if r.get("corpus_kind") else "",
                                    ORIGEM_RAG.get(r.get("relevance_basis"), ""))))
    for label, part in (("ENEM (40 consultas)", enem), ("chat (20 perguntas)", chat)):
        hit, mrr = part.get("hit_at_8"), part.get("mrr")
        # Uma rodada só do ENEM grava general_chat: null.
        part_note = "falta o corpus de notas do chat" if part is chat and "general_chat" in r and not chat else note
        b.add(s, f"Hit@8, {label}", pct(hit), "≥ 80%", None if hit is None else hit >= 0.8, src, part_note)
        b.add(s, f"MRR, {label}", num(mrr), "≥ 0,50", None if mrr is None else mrr >= 0.5, src, part_note)
    faith = human.get("faithfulness_both_raters")
    prec = human.get("citation_precision")
    rel = human.get("mean_relevance")
    answered = bool(human.get("answers"))
    pending = "julgamento humano pendente" if r and not answered else ""
    b.add(s, "Fidelidade das respostas (humana)", pct(faith) if answered else None, "≥ 80% de 20 respostas",
          None if not answered else faith >= 0.8, src, pending)
    b.add(s, "Precisão das citações", pct(prec) if answered else None, "≥ 80%",
          None if not answered else prec >= 0.8, src, pending)
    b.add(s, "Relevância da resposta (1–5, dois avaliadores)", num(rel) if answered else None, "média ≥ 4",
          None if not answered else rel >= 4, src, pending)


def _generation(b: _Builder):
    s = "Geração de questões derivadas"
    src = "derive-report.json"
    reports = b.json(src)
    if not reports:
        for name, target in (("Formato válido", "≥ 95% das gerações"), ("Diversidade", "≥ 90% das triplas"),
                             ("Latência mediana", "≤ 30 s")):
            b.add(s, name, None, target, None, src)
    else:
        b.board.tables["generation"] = reports
        for r in reports:
            tag = f"{r.get('model')} / {r.get('split')}"
            note = _data_kind(not r.get("synthetic", True))
            b.add(s, f"Formato válido, {tag}", pct(r.get("formatRate")), "≥ 95% das gerações", r.get("meetsFormat"), src, note)
            b.add(s, f"Diversidade, {tag}", pct(r.get("diversityRate")), "≥ 90% das triplas", r.get("meetsDiversity"), src, note)
            lat = r.get("medianSeconds")
            meets_lat = r.get("meetsLatency")
            if lat is None and meets_lat is None:
                b.add(s, f"Latência mediana, {tag}", "—", "≤ 30 s (local)", INFO, src, "não medida na geração em nuvem")
            else:
                b.add(s, f"Latência mediana, {tag}", seconds(lat), "≤ 30 s", meets_lat, src, note)

    src = "labelled.jsonl"
    rows = _load_jsonl(b.root / src, b.board.errors)
    if not rows:
        base_lotes, rotulo_lotes = pasta_de_lotes(b.root, b.json("pipeline-run.json"))
        if base_lotes.is_dir():
            for pasta in sorted(p for p in base_lotes.iterdir() if p.is_dir()):
                arq = pasta / "labelled.jsonl"
                if arq.is_file():
                    rows = (rows or []) + (_load_jsonl(arq, b.board.errors) or [])
                    src = f"{rotulo_lotes}{pasta.name}/labelled.jsonl"
    if not rows:
        b.add(s, "Taxa de questões derivadas válidas por modelo", None, "comparar entre modelos", None, src)
        return
    per: dict[str, list[int]] = {}
    for row in rows:
        counts = per.setdefault(row.get("model", "?"), [0, 0])
        counts[0] += 1 if row.get("questaoValida") else 0
        counts[1] += 1
    table = [{"modelo": m, "válidas": v, "total": t, "taxa": v / t} for m, (v, t) in sorted(per.items())]
    b.board.tables["valid_rate"] = table
    for r in table:
        b.add(s, f"Questões válidas, {r['modelo']}", f"{100 * r['taxa']:.1f}% ({r['válidas']}/{r['total']})",
              "comparar entre modelos", INFO, src, "rótulos humanos sobre texto sintético")


def _labelling(b: _Builder):
    s, src = "Rotulagem", "label-agreement.json"
    r = b.json(src) or {}
    kappa = r.get("kappa")
    if not r:
        b.add(s, "Kappa de Cohen (questao_valida)", None, "κ ≥ 0,60", None, src)
        return
    b.add(s, "Kappa de Cohen (questao_valida)", num(kappa) if kappa is not None else "indefinido",
          "κ ≥ 0,60", bool(r.get("meetsTarget")), src, f"{r.get('paired', 0)} itens pareados")
    for crit, k in sorted((r.get("criteriaKappa") or {}).items()):
        b.add(s, f"Kappa, {crit}", num(k) if k is not None else "indefinido", "informativo", INFO, src)
    b.add(s, "Discordâncias para adjudicar", str(len(r.get("disagreements") or [])), "informativo", INFO, src)


def _classifier(b: _Builder):
    s, src = "Classificador de validade", "validity-report.json"
    r = b.json(src) or {}
    results = r.get("results") or []
    selected = r.get("selected")
    chosen = next((x for x in results if not x.get("baseline") and x.get("family") == selected), None)
    if not results or chosen is None:
        for name, target in (("F1 da classe inválida no teste 2024", "vence os dois baselines"),
                             ("Recall da classe inválida", "≥ 0,80"), ("PR-AUC", "informativo"),
                             ("Brier", "informativo")):
            b.add(s, name, None, target, None, src)
        return
    b.board.tables["classifier"] = [
        {"família": x.get("family"), "baseline": x.get("baseline"), "parâmetros": x.get("params"),
         "F1 CV": x.get("cvF1Mean"), "F1 teste": (x.get("test") or {}).get("f1"),
         "precisão": (x.get("test") or {}).get("precision"), "recall": (x.get("test") or {}).get("recall"),
         "PR-AUC": (x.get("test") or {}).get("prAuc"), "Brier": (x.get("test") or {}).get("brier")}
        for x in results]
    test = chosen.get("test") or {}
    note = f"modelo escolhido: {chosen.get('family')} {chosen.get('params', '')}".strip()
    b.add(s, "F1 da classe inválida no teste 2024", num(test.get("f1")), "vence os dois baselines",
          chosen.get("beatsBaselines"), src, note)
    if r.get("thresholdRule") == "aceite":
        alvo = r.get("acceptRateTarget") or 0.8
        aceite = 1 - (test.get("rejectionRate") or 0)
        b.add(s, "Taxa de aceite no teste 2024", num(aceite), f"≈ {alvo:.2f} (limiar pela taxa de aceite no dev)".replace(".", ","),
              abs(aceite - alvo) <= 0.15, src)
        b.add(s, "Recall da classe inválida", num(test.get("recall")), "informativo", INFO, src)
    else:
        b.add(s, "Recall da classe inválida", num(test.get("recall")), "≥ 0,80", chosen.get("meetsRecall"), src)
    b.add(s, "Precisão", num(test.get("precision")), "informativo", INFO, src)
    b.add(s, "PR-AUC", num(test.get("prAuc")), "informativo", INFO, src)
    b.add(s, "Brier", num(test.get("brier"), 3), "informativo", INFO, src)


def _enem_eval(b: _Builder):
    s, src = "Modelo ENEM: com e sem", "enem-eval.json"
    r = b.json(src) or {}
    w, wo = r.get("withModel") or {}, r.get("withoutModel") or {}
    note = _data_kind(r.get("real")) if r else ""
    b.add(s, "Questões inválidas servidas, sem o modelo", pct(wo.get("invalidRate")), "informativo", INFO, src, note)
    b.add(s, "Questões inválidas servidas, com o modelo", pct(w.get("invalidRate")), "menor que sem o modelo",
          None if not r else w.get("invalidRate", 1) < wo.get("invalidRate", 0), src, note)
    b.add(s, "Válidas mantidas pelo modelo", pct(r.get("validKept")), "informativo", INFO, src, note)
    b.add(s, "Inválidas bloqueadas pelo modelo", pct(r.get("invalidBlocked")), "informativo", INFO, src, note)


def _socratic(b: _Builder):
    s, src = "Modelo socrático: com e sem", "socratic-eval.json"
    r = b.json(src) or {}
    w, wo = r.get("withModel") or {}, r.get("withoutModel") or {}
    note = _data_kind(r.get("real")) if r else ""
    if r:
        b.board.tables["socratic"] = [
            {"condição": "com o modelo", **w}, {"condição": "sem o modelo", **wo}]
    p = r.get("mcnemarP")
    b.add(s, "Turno socrático válido, com o modelo", pct(w.get("validTurnRate")),
          "acima do baseline, McNemar p < 0,05", r.get("beatsBaseline") if r else None, src,
          f"sem o modelo: {pct(wo.get('validTurnRate'))}; p = {num(p, 4)}" if r else "")
    b.add(s, "Vazamento da resposta, com o modelo", pct(w.get("leakRate")), "não pior que o baseline",
          None if not r else w.get("leakRate", 1) <= wo.get("leakRate", 0), src,
          f"sem o modelo: {pct(wo.get('leakRate'))}" if r else "")
    b.add(s, "Resposta em português, com o modelo", pct(w.get("portugueseRate")), "não pior que o baseline",
          None if not r else w.get("portugueseRate", 0) >= wo.get("portugueseRate", 1), src,
          f"sem o modelo: {pct(wo.get('portugueseRate'))}" if r else "")

    sheet = _load_csv(b.root / "socratic-blind.csv", b.board.errors)
    key = _load_csv(b.root / "socratic-blind-key.csv", b.board.errors)
    with_scores, without_scores = blind_scores(sheet, key)
    if with_scores:
        mw, mwo = sum(with_scores) / len(with_scores), sum(without_scores) / len(without_scores)
        b.add(s, "Nota pedagógica cega (1–5), com o modelo", f"{mw:.2f}", "não inferior ao baseline",
              mw >= mwo, "socratic-blind.csv", f"sem o modelo: {mwo:.2f}; {len(with_scores)} cenários avaliados")

    human = b.json("socratic-human.json") or {}
    mean = (human.get("comModelo") or {}).get("media")
    b.add(s, "Nota cega de duas pessoas (critério de promoção)", None if mean is None else f"{mean:.2f}",
          "média ≥ 3,5 e as duas preferem o modelo", human.get("atingeMeta") if human else None,
          "socratic-human.json",
          f"{human.get('avaliadores', 0)} pessoas, {human.get('cenarios', 0)} cenários, sem o modelo "
          f"{(human.get('semModelo') or {}).get('media', 0):.2f}" if human
          else "avaliação humana cega pendente (src/socratic/nota_cega.py)")


def blind_scores(sheet: Optional[list[dict]], key: Optional[list[dict]]) -> tuple[list[float], list[float]]:
    """Notas 1–5 da planilha cega, desembaralhadas pela chave. Só conta
    cenários com as duas notas preenchidas."""
    if not sheet or not key:
        return [], []
    order = {row.get("cenario"): row for row in key}
    with_scores, without_scores = [], []
    for row in sheet:
        k = order.get(row.get("cenario"))
        try:
            a, b = float(row.get("nota_a", "")), float(row.get("nota_b", ""))
        except ValueError:
            continue
        if not k:
            continue
        scores = {k.get("a"): a, k.get("b"): b}
        if "with" in scores and "without" in scores:
            with_scores.append(scores["with"])
            without_scores.append(scores["without"])
    return with_scores, without_scores


def _bench(b: _Builder):
    s, src = "Execução local", "bench.json"
    r = b.json(src) or {}
    d, t, m = r.get("derive") or {}, r.get("tutor") or {}, r.get("machine") or {}
    machine = (f"{r.get('model')} em {m.get('os')}/{m.get('arch')}, {m.get('cpus')} CPUs, "
               f"{m.get('ramGB', 0):.0f} GB RAM, {m.get('vramGB', 0):.0f} GB VRAM") if r else ""
    med = d.get("medianSeconds")
    b.add(s, "Três questões derivadas (mediana)", seconds(med), "≤ 30 s",
          d.get("meetsLatency"), src, machine)
    med = t.get("medianSeconds")
    b.add(s, "Resposta do tutor (mediana)", seconds(med), "≤ 10 s",
          t.get("meetsLatency"), src, machine)


SECTIONS: list[Callable[[_Builder], None]] = [_rag, _generation, _labelling, _classifier, _enem_eval, _socratic, _bench]


def build(root: Path) -> Board:
    b = _Builder(Path(root))
    for section in SECTIONS:
        section(b)
    return b.board


REPORT_FILES = {
    "rag": "rag-report.json", "derive": "derive-report.json", "agreement": "label-agreement.json",
    "validity": "validity-report.json", "enem": "enem-eval.json", "socratic": "socratic-eval.json",
    "plausibility": "socratic-human.json", "bench": "bench.json",
    "filtro": "filtro-eval.json", "pipeline": "pipeline-run.json", "juizes": "juizes-report.json",
}

# Arquivos em formato de planilha que o dashboard mostra na aba "Planilhas".
TABLE_FILES = [
    "labelled.jsonl", "labeling/sheet-a.csv", "labeling/sheet-b.csv", "labeling/disagreements.csv",
    "socratic-blind.csv", "derived.jsonl", "base-questions.jsonl",
    "features.jsonl",
]


def load_reports(root: Path) -> dict[str, Any]:
    """Os relatórios crus, para os gráficos. Ausente = None."""
    errors: list[str] = []
    out = {key: _load_json(Path(root) / name, errors) for key, name in REPORT_FILES.items()}
    out["labelled"] = _load_jsonl(Path(root) / "labelled.jsonl", errors)
    out["blind"] = blind_scores(_load_csv(Path(root) / "socratic-blind.csv", errors),
                                _load_csv(Path(root) / "socratic-blind-key.csv", errors))
    return out


def pipeline_steps(run: Optional[dict]) -> list[dict]:
    """Os passos da última execução do pipeline (pipeline-run.json), na ordem em que rodaram."""
    if not run:
        return []
    return [{"passo": nome, "ok": bool(info.get("ok")), "segundos": info.get("segundos"), "erro": info.get("erro", ""),
             "pulado": bool(info.get("pulado")), "motivo": info.get("motivo", "")}
            for nome, info in (run.get("passos") or {}).items()]


def step_label(step: dict) -> str:
    """A situação de um passo da última execução: ok, pulado (com o motivo) ou a falha."""
    if step.get("pulado"):
        return "– pulado" + (f": {step['motivo']}" if step.get("motivo") else "")
    return "✓ ok" if step.get("ok") else f"✗ {step.get('erro', '')}"


def inference_note(run: Optional[dict]) -> Optional[str]:
    """Qual modelo pontuou as inferências da última execução, ou por que ela não pontuou. A API serve a versão em
    Production, que pode não ser o modelo que esta execução treinou."""
    inf = (run or {}).get("inferencia")
    if not inf:
        return None
    rodada = run.get("rodada", "—")
    if inf.get("pulado"):
        return f"A execução {rodada} pulou a inferência: {inf.get('motivo') or 'sem motivo registrado'}."
    fonte = inf.get("modelSource") or "?"
    return (f"A execução {rodada} gravou {inf.get('inferencias', 0)} inferências com {fonte} "
            f"v{inf.get('modelVersion') or '—'}, o modelo que a API serve (não necessariamente o desta execução).")


STATUS_FILE, LOG_FILE = "pipeline-status.json", "pipeline-run.log"
STATUS_ICON = {"ok": "✓", "rodando": "●", "falhou": "✗", "pendente": "○", "pulado": "–"}


def read_status(root: Path) -> Optional[dict]:
    """A situação ao vivo do pipeline (pipeline-status.json); None se ele nunca rodou aqui."""
    return _load_json(Path(root) / STATUS_FILE, [])


def status_progress(status: dict) -> tuple[int, int]:
    """(passos prontos, total) para a barra de progresso."""
    passos = status.get("passos") or []
    return sum(1 for p in passos if p.get("situacao") in ("ok", "pulado")), len(passos)


def log_tail(root: Path, lines: int = 40) -> str:
    try:
        text = (Path(root) / LOG_FILE).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def best_of_n_rows(filtro: Optional[dict]) -> list[dict]:
    """Uma linha por escopo do Best-of-N de filtro-eval.json (o uso do modelo no app)."""
    if not filtro:
        return []
    return [{"escopo": nome, "bases": b.get("baseQuestions"), "sorteio": b.get("randomPickValid"),
             "escolha": b.get("bestPickValid"), "ganho": b.get("bestPickGain"), "fallback": b.get("fallbackRate"),
             "comFallback": b.get("validWithFallback")}
            for nome, b in (filtro.get("bestOfN") or {}).items()]


AREAS = ("linguagens", "humanas", "natureza", "matematica")
AREA_NOME = {"linguagens": "Linguagens", "humanas": "Humanas", "natureza": "Natureza", "matematica": "Matemática"}
CRITERIOS = {
    "consistente_gabarito": "gabarito consistente",
    "mesmo_conteudo": "mesmo conteúdo do original",
    "independente": "independente do original",
    "resposta_unica": "uma só resposta certa",
}


# As regras que o pipeline registra em pipeline-run.json (regraDoRotulo; a regra em si está em src/enem/juiz.py e no
# ADR 0019). O texto de cada uma, em português simples, está no glossário: chaves regra_do_rotulo_<regra em minúsculas>.
REGRAS_DO_ROTULO = ("completa", "estrita", "humana", "questaoValida", "mista")


def regra_do_rotulo(run: Optional[dict], lotes: Optional[list[dict]] = None) -> Optional[str]:
    """A chave da regra que definiu as inválidas: a da última execução; sem execução, a que o pipeline usaria
    para esses lotes. None quando não dá para saber (execução de antes de a regra ser registrada)."""
    if run:
        return run.get("regraDoRotulo") if run.get("regraDoRotulo") in REGRAS_DO_ROTULO else None
    if not lotes:
        return None
    com_juiz = {bool(l.get("temJuiz")) for l in lotes}
    return "completa" if com_juiz == {True} else "questaoValida" if com_juiz == {False} else "mista"


def _verdadeiro(valor: Any) -> bool:
    return valor is True or str(valor).strip().lower() in ("true", "1", "sim")


def resumir_lote(nome: str, linhas: list[dict]) -> dict:
    """Um lote de questões derivadas (as linhas de labelled*.jsonl) em números por área: quantas há, quantas o
    juiz ou as pessoas marcaram como inválidas e onde reprovaram. Campos do juiz ausentes (lote humano) ficam de fora."""
    por_area = {a: {"itens": 0, "invalidos": 0, "comandoDiscorda": 0, "naoMantemArea": 0, "copiaTexto": 0,
                    "criterios": {c: 0 for c in CRITERIOS}} for a in AREAS}
    tem_juiz = False
    for r in linhas:
        a = por_area.setdefault(r.get("area", "?"), {"itens": 0, "invalidos": 0, "comandoDiscorda": 0,
                                                     "naoMantemArea": 0, "copiaTexto": 0,
                                                     "criterios": {c: 0 for c in CRITERIOS}})
        a["itens"] += 1
        a["invalidos"] += 0 if _verdadeiro(r.get("questaoValida")) else 1
        if "judgeCommandAgrees" in r:
            tem_juiz = True
            a["comandoDiscorda"] += 0 if _verdadeiro(r.get("judgeCommandAgrees")) else 1
            a["naoMantemArea"] += 0 if _verdadeiro(r.get("judgeKeepsArea")) else 1
            a["copiaTexto"] += 1 if _verdadeiro(r.get("judgeCopiedText")) else 0
        criterios = r.get("judgeCriteria")
        if isinstance(criterios, dict):
            for c in CRITERIOS:
                if criterios.get(c) is False:
                    a["criterios"][c] += 1
    por_area = {k: v for k, v in por_area.items() if v["itens"]}
    itens = sum(v["itens"] for v in por_area.values())
    invalidos = sum(v["invalidos"] for v in por_area.values())
    return {
        "lote": nome, "itens": itens, "invalidos": invalidos,
        "bases": len({r.get("baseId") for r in linhas}), "idsBase": sorted({str(r.get("baseId")) for r in linhas}),
        "dev": sum(1 for r in linhas if r.get("split") == "dev"), "teste": sum(1 for r in linhas if r.get("split") == "test"),
        "basesDev": len({r.get("baseId") for r in linhas if r.get("split") == "dev"}),
        "basesTeste": len({r.get("baseId") for r in linhas if r.get("split") == "test"}),
        "origem": sorted({str(r.get("labelSource") or "humano") for r in linhas}),
        "gerador": sorted({str(r["model"]) for r in linhas if r.get("model")}),
        "juiz": sorted({str(r["verifier"]) for r in linhas if r.get("verifier")}) if tem_juiz else [],
        "temJuiz": tem_juiz, "porArea": por_area,
    }


def somar_lotes(lotes: list[dict]) -> dict:
    """Todos os lotes como um conjunto só: os números de resumir_lote somados por área. O dashboard não põe um
    lote contra outro, porque cada lote mistura gerador, modelo, filtro prévio e tamanho de amostra."""
    por_area: dict[str, dict] = {}
    for lote in lotes:
        for area, v in lote["porArea"].items():
            soma = por_area.setdefault(area, {"itens": 0, "invalidos": 0, "comandoDiscorda": 0, "naoMantemArea": 0,
                                              "copiaTexto": 0, "criterios": {c: 0 for c in CRITERIOS}})
            for k in ("itens", "invalidos", "comandoDiscorda", "naoMantemArea", "copiaTexto"):
                soma[k] += v.get(k, 0)
            for c in CRITERIOS:
                soma["criterios"][c] += (v.get("criterios") or {}).get(c, 0)
    por_area = {a: por_area[a] for a in [*AREAS, *sorted(set(por_area) - set(AREAS))] if a in por_area}
    return {"itens": sum(v["itens"] for v in por_area.values()),
            "invalidos": sum(v["invalidos"] for v in por_area.values()), "porArea": por_area}


def _tem_lotes(pasta: Path) -> bool:
    if not pasta.is_dir():
        return False
    return any(
        (sub / n).is_file()
        for sub in pasta.iterdir()
        if sub.is_dir()
        for n in ("labelled.jsonl", "labelled-silver.jsonl")
    )


def pasta_de_lotes(root: Path, pipeline: dict | None = None) -> tuple[Path, str]:
    """Resolve a pasta de lotes usada pelo pipeline dentro de root (com fallback para input-humano / input).

    Retorna (caminho_em_disco, rotulo_para_tela). Como o dashboard monta ./data em /data, caminhos
    gravados em pipeline-run.json (ex.: "data/input-humano" ou "/repo/data/input-humano") são
    remapeados para a subpasta equivalente em root quando ela existe.
    """
    raiz = Path(root)
    entrada = str((pipeline or {}).get("entrada") or "").strip()
    if entrada:
        partes = [p for p in Path(entrada.replace("\\", "/")).parts if p not in ("", "/", ".")]
        candidatos: list[Path] = []
        if "data" in partes:
            idx = len(partes) - 1 - partes[::-1].index("data")
            rel = partes[idx + 1:]
            if rel:
                candidatos.append(raiz.joinpath(*rel))
        elif partes:
            candidatos.append(raiz.joinpath(*partes))
            candidatos.append(raiz / partes[-1])
        direto = Path(entrada)
        if direto.is_absolute():
            candidatos.append(direto)
        for cand in candidatos:
            if _tem_lotes(cand):
                try:
                    rotulo = f"data/{cand.relative_to(raiz).as_posix()}/"
                except ValueError:
                    rotulo = entrada.rstrip("/") + "/"
                return cand, rotulo
    for sub in ("input-humano", "input"):
        cand = raiz / sub
        if _tem_lotes(cand):
            return cand, f"data/{sub}/"
    return raiz / "input-humano", "data/input-humano/"


def load_lotes(root: Path, pipeline: dict | None = None) -> list[dict]:
    """Os lotes de entrada do pipeline (labelled.jsonl ou labelled-silver.jsonl), resumidos."""
    base, _ = pasta_de_lotes(root, pipeline)
    saida: list[dict] = []
    if not base.is_dir():
        return saida
    for pasta in sorted(p for p in base.iterdir() if p.is_dir()):
        arquivo = next((pasta / n for n in ("labelled.jsonl", "labelled-silver.jsonl") if (pasta / n).is_file()), None)
        linhas = _load_jsonl(arquivo, []) if arquivo else None
        if linhas:
            resumo = resumir_lote(pasta.name, linhas)
            resumo.update(manifesto_do_lote(pasta))
            saida.append(resumo)
    return saida


def manifesto_do_lote(pasta: Path) -> dict:
    """O lote.json opcional da pasta: nome legível e descrição para a tela. Sem ele (ou ilegível), o nome é o da
    pasta. O pipeline ignora este arquivo; o campo "lote" continua sendo o nome da pasta."""
    dados = _load_json(Path(pasta) / "lote.json", [])
    dados = dados if isinstance(dados, dict) else {}
    texto = lambda k: str(dados.get(k) or "").strip()
    return {"pasta": Path(pasta).name, "nome": texto("nome") or Path(pasta).name, "descricao": texto("descricao"),
            "modelo": texto("modelo"), "filtroPrevio": texto("filtro_previo")}


def load_rotulagem(root: Path) -> list[dict]:
    """O andamento da rotulagem humana: por planilha de root/labeling/<lote>/, quantas linhas há e quantas já
    têm os quatro critérios preenchidos."""
    base = Path(root) / "labeling"
    saida: list[dict] = []
    if not base.is_dir():
        return saida
    for pasta in sorted(p for p in base.iterdir() if p.is_dir()):
        for nome in ("pilot-a", "pilot-b", "sheet-a", "sheet-b"):
            linhas = _load_csv(pasta / f"{nome}.csv", [])
            if linhas is None:
                continue
            feitas = sum(1 for r in linhas if all(str(r.get(c) or "").strip() for c in CRITERIOS))
            saida.append({"lote": pasta.name, "planilha": nome, "itens": len(linhas), "preenchidos": feitas})
    return saida


def grade_de_hiperparametros(relatorio: Optional[dict]) -> list[dict]:
    """Uma linha por configuração testada na busca de hiperparâmetros (validity-report.json, campo grid)."""
    linhas = []
    for r in (relatorio or {}).get("results") or []:
        melhor = r.get("params")
        for g in r.get("grid") or []:
            linhas.append({"familia": r["family"], "params": str(g.get("params")), "cvF1": g.get("cvF1Mean"),
                           "cvF1Desvio": g.get("cvF1Std"), "escolhida": str(g.get("params")) == str(melhor)})
    return linhas


def comparacao_de_modelos(relatorio: Optional[dict]) -> list[dict]:
    """A tabela baseline × modelos: métricas da classe inválida em CV, LOGO, CV aninhada e teste 2024."""
    out = []
    selecionado = (relatorio or {}).get("selected")
    for r in (relatorio or {}).get("results") or []:
        cv = r.get("cv") or {}
        teste = r.get("test") or {}
        out.append({
            "familia": r["family"], "baseline": bool(r.get("baseline")),
            "escolhido": (not r.get("baseline")) and r["family"] == selecionado,
            "params": r.get("params", ""), "cv": r.get("cvF1Mean"), "cvDesvio": r.get("cvF1Std"),
            "cvRocAuc": cv.get("rocAuc") if cv.get("rocAuc") is not None else r.get("cvRocAucMean"),
            "cvPrecisao": cv.get("precision"), "cvRecall": cv.get("recall"), "cvBrier": cv.get("brier"),
            "logo": (r.get("logo") or {}).get("f1"), "aninhada": (r.get("nestedCv") or {}).get("f1Mean"),
            "teste": teste.get("f1"), "recall": teste.get("recall"), "precisao": teste.get("precision"),
            "prAuc": teste.get("prAuc"), "testeRocAuc": teste.get("rocAuc"), "testeBrier": teste.get("brier"),
            "configuracoes": len(r.get("grid") or []),
        })
    return out


ROTULOS_DOS_GRUPOS = {"embeddings": "só embeddings", "lexicais": "só lexicais", "juiz": "só juiz", "todos": "todos"}


def _rotulo_do_grupo(x: dict) -> str:
    nome = ROTULOS_DOS_GRUPOS.get(x["key"], x["key"])
    return f"{nome} ({x['columns']})" if x.get("columns") else nome
SINAL_MINIMO = 0.60  # abaixo disso o ROC-AUC dentro de um lote não se distingue bem do acaso (0,5)


def grupos_de_atributos(relatorio: Optional[dict]) -> Optional[dict]:
    """A comparação "só embeddings / só lexicais / todos" do relatório do treino (campo featureGroups).

    Devolve {"familia", "params", "grupos": [{"chave", "rotulo", "colunas", "cv", "teste"}], "lotes": [{"lote",
    "grupo", "rotulo", "cv", "teste", "itens", "invalidas"}]} ou None quando o relatório não tem a comparação
    (relatórios antigos ou treino só com os 8 atributos do app)."""
    g = (relatorio or {}).get("featureGroups")
    if not g or not g.get("groups"):
        return None
    grupos = [{"chave": x["key"], "rotulo": _rotulo_do_grupo(x), "colunas": x.get("columns"),
               "cv": x.get("cvRocAuc"), "teste": x.get("testRocAuc")} for x in g["groups"]]
    lotes = [{"lote": lote, "grupo": x["key"], "rotulo": _rotulo_do_grupo(x),
              "cv": v.get("cvRocAuc"), "teste": v.get("testRocAuc"),
              "itens": (v.get("devItems") or 0) + (v.get("testItems") or 0),
              "invalidas": (v.get("devInvalid") or 0) + (v.get("testInvalid") or 0)}
             for x in g["groups"] for lote, v in (x.get("byBatch") or {}).items()]
    return {"familia": g.get("family", ""), "params": g.get("params", ""), "grupos": grupos, "lotes": lotes}


def leitura_dos_grupos(comparacao: Optional[dict]) -> list[str]:
    """Frases em português simples que dizem o que a comparação mostra (para o dashboard); vazio sem comparação."""
    if not comparacao:
        return []
    por = {x["chave"]: x for x in comparacao["grupos"]}
    emb, lex, todos = por.get("embeddings"), por.get("lexicais"), por.get("todos")
    num_ = lambda v: "—" if v is None else f"{v:.2f}".replace(".", ",")
    frases = []
    if emb and lex and todos and None not in (emb["cv"], lex["cv"], todos["cv"]):
        frases.append(f"Na validação cruzada, os atributos de embedding sozinhos chegam a ROC-AUC {num_(emb['cv'])}, "
                      f"os lexicais sozinhos a {num_(lex['cv'])} e os dois juntos a {num_(todos['cv'])}.")
        if lex["cv"] >= todos["cv"] - 0.02 and emb["cv"] < todos["cv"] - 0.05:
            frases.append("Os atributos de embedding quase não acrescentam: sem eles o modelo faz praticamente o mesmo. "
                          "Tirá-los do modelo seria uma decisão à parte; este relatório só mede.")
        elif emb["cv"] >= todos["cv"] - 0.02 and lex["cv"] < todos["cv"] - 0.05:
            frases.append("Quase todo o sinal vem dos atributos de embedding.")
        else:
            frases.append("Os dois grupos contribuem.")
    juiz = por.get("juiz")
    if juiz and juiz["cv"] is not None:
        frases.append(f"Os vereditos do juiz local sozinhos chegam a ROC-AUC {num_(juiz['cv'])} na validação cruzada "
                      f"e {num_(juiz['teste'])} no teste 2024.")
    for lote in sorted({x["lote"] for x in comparacao["lotes"]}):
        cvs = [x["cv"] for x in comparacao["lotes"] if x["lote"] == lote and x["cv"] is not None]
        if cvs and max(cvs) < SINAL_MINIMO:
            frases.append(f"Dentro do lote {lote}, nenhum grupo mostra sinal claro (melhor ROC-AUC {num_(max(cvs))}): "
                          "a nota alta de quando os lotes se misturam vem em boa parte de reconhecer de qual lote a "
                          "questão veio.")
    return frases


def _selecionado(relatorio: Optional[dict]) -> Optional[dict]:
    """O resultado do modelo escolhido (campo selected) no relatório do treino, ou None."""
    escolhido = (relatorio or {}).get("selected")
    return next((r for r in (relatorio or {}).get("results") or [] if r.get("family") == escolhido and not r.get("baseline")),
                None)


def _confusao(metricas: Optional[dict]) -> Optional[dict]:
    """{"tp","fp","fn","tn"} de um bloco de métricas, ou None se faltar algum (relatórios anteriores à matriz de confusão)."""
    c = (metricas or {}).get("confusion")
    if not isinstance(c, dict) or not all(isinstance(c.get(k), (int, float)) for k in ("tp", "fp", "fn", "tn")):
        return None
    return {k: int(c[k]) for k in ("tp", "fp", "fn", "tn")}


def matrizes_de_confusao(relatorio: Optional[dict]) -> Optional[dict]:
    """As matrizes de confusão do modelo escolhido na CV agrupada e no teste 2024 (campo confusion de cv e test).

    Devolve {"familia", "params", "cv", "teste"} com cada matriz como {"tp","fp","fn","tn"} ou None; None inteiro
    quando o relatório não tem nenhuma (relatórios antigos)."""
    r = _selecionado(relatorio)
    if not r:
        return None
    cv, teste = _confusao(r.get("cv")), _confusao(r.get("test"))
    if cv is None and teste is None:
        return None
    return {"familia": r["family"], "params": r.get("params", ""), "cv": cv, "teste": teste}


def curva_pr(relatorio: Optional[dict]) -> Optional[dict]:
    """A curva precisão × recall do modelo escolhido no teste 2024 (campo prCurve) e os pontos dos baselines.

    Os baselines só decidem sim ou não, então cada um é um ponto (recall, precisão) no limiar dele, lido do teste.
    Devolve {"familia", "params", "prevalencia", "recall", "precisao", "modelo", "baselines"} ou None quando o
    relatório não tem a curva (relatórios antigos) ou ela está vazia."""
    c = (relatorio or {}).get("prCurve")
    if not c or not c.get("recall") or len(c["recall"]) != len(c.get("precision") or []):
        return None
    r = _selecionado(relatorio) or {}
    teste = r.get("test") or {}
    ponto = lambda t: {"recall": t.get("recall"), "precisao": t.get("precision")}
    return {"familia": c.get("family", ""), "params": c.get("params", ""), "prevalencia": c.get("prevalence"),
            "recall": list(c["recall"]), "precisao": list(c["precision"]), "modelo": ponto(teste),
            "baselines": [{"familia": b["family"], **ponto(b.get("test") or {})}
                          for b in (relatorio or {}).get("results") or [] if b.get("baseline")]}


ROTULOS_DOS_PARAMETROS = {"k": "k (vizinhos)", "max_depth": "profundidade máxima", "n_estimators": "número de árvores",
                          "C": "C (regularização)"}
LACUNA_PEQUENA, LACUNA_GRANDE = 0.05, 0.15  # diferença de F1 treino − validação que separa "generaliza" de "decorou"


def treino_x_validacao(relatorio: Optional[dict]) -> Optional[dict]:
    """A nota do treino ao lado da nota fora do fold para a família escolhida (campos validationCurves e grid).

    Devolve {"familia", "params", "curvas": [{"param", "rotulo", "selecionado", "valores", "treinoF1", "validacaoF1",
    "treinoAuc", "validacaoAuc"}], "escolhida": {"treinoF1", "validacaoF1", "lacuna"}} ou None quando o relatório não
    tem as notas de treino (relatórios antigos). "escolhida" é a configuração escolhida; as curvas podem vir vazias."""
    r = _selecionado(relatorio)
    if not r:
        return None
    g = next((g for g in r.get("grid") or [] if str(g.get("params")) == str(r.get("params"))), None)
    if not g or g.get("trainF1Mean") is None or g.get("cvF1Mean") is None:
        return None
    curvas = []
    for c in ((relatorio or {}).get("validationCurves") or {}).get("curves") or []:
        if not c.get("values"):
            continue
        curvas.append({"param": c["param"], "rotulo": ROTULOS_DOS_PARAMETROS.get(c["param"], c["param"]),
                       "selecionado": c.get("selected"), "valores": list(c["values"]),
                       "treinoF1": list(c.get("trainF1") or []), "validacaoF1": list(c.get("valF1") or []),
                       "treinoAuc": list(c.get("trainRocAuc") or []), "validacaoAuc": list(c.get("valRocAuc") or [])})
    return {"familia": r["family"], "params": r.get("params", ""), "curvas": curvas,
            "escolhida": {"treinoF1": g["trainF1Mean"], "validacaoF1": g["cvF1Mean"],
                          "lacuna": g["trainF1Mean"] - g["cvF1Mean"]}}


def leitura_do_ajuste(tv: Optional[dict]) -> list[str]:
    """Frases em português simples sobre sobreajuste a partir de treino_x_validacao; vazio sem dados."""
    if not tv:
        return []
    e = tv["escolhida"]
    num_ = lambda v: "—" if v is None else f"{v:.2f}".replace(".", ",")
    frases = [f"A configuração escolhida ({tv['familia']}, {tv['params']}) tem F1 {num_(e['treinoF1'])} nas questões em que "
              f"treinou e {num_(e['validacaoF1'])} nas que nunca viu (fora do fold)."]
    if e["lacuna"] >= LACUNA_GRANDE:
        frases.append("A diferença é grande: sinal de sobreajuste, o modelo decorou parte do treino e acerta menos em "
                      "questões novas. A nota que vale é a de fora do fold.")
    elif e["lacuna"] <= LACUNA_PEQUENA:
        frases.append("A diferença é pequena: o modelo não está decorando o treino e a nota se mantém em questões novas.")
    else:
        frases.append("A diferença é moderada: algum sobreajuste, mas a nota fora do fold ainda é a melhor estimativa do "
                      "que acontece com questões novas.")
    for c in tv["curvas"]:
        if c["treinoF1"] and c["validacaoF1"]:
            frases.append(f"Variando {c['rotulo']}, o F1 fora do fold fica entre {num_(min(c['validacaoF1']))} e "
                          f"{num_(max(c['validacaoF1']))}, enquanto o do treino vai de {num_(min(c['treinoF1']))} a "
                          f"{num_(max(c['treinoF1']))}.")
    if len(frases) > 2:
        frases.append("Se a curva do treino sobe e a de fora do fold não acompanha, mais complexidade só decora o treino.")
    return frases


def ganho_principal(filtro: Optional[dict]) -> Optional[dict]:
    """Os números principais da aba Ganho no escopo "all" de filtro-eval.json: Best-of-N puro e com reserva
    da questão original do ENEM, em pontos percentuais e com intervalos de 95% quando houver."""
    b = ((filtro or {}).get("bestOfN") or {}).get("all")
    if not b or b.get("bestPickGain") is None:
        return None
    ci = b.get("ci95") or {}
    ic = ci.get("bestPickGain")
    ic_fb = ci.get("withFallbackGain")
    fb_gain = b.get("withFallbackGain")
    return {
        "pp": 100 * b["bestPickGain"],
        "ic95": [100 * x for x in ic] if ic and len(ic) == 2 else None,
        "sorteio": b.get("randomPickValid"),
        "escolha": b.get("bestPickValid"),
        "bases": b.get("baseQuestions"),
        "comFallback": b.get("validWithFallback"),
        "ganhoComFallbackPp": 100 * fb_gain if fb_gain is not None else None,
        "ic95ComFallback": [100 * x for x in ic_fb] if ic_fb and len(ic_fb) == 2 else None,
        "fallback": b.get("fallbackRate"),
        "mediaCandidatas": b.get("meanCandidates"),
    }


def _tem_conteudo(path: Path) -> bool:
    """O arquivo existe e traz algo: JSON que não é vazio ({} ou []), JSONL com uma linha, CSV com uma linha de dados.
    Um arquivo que não dá para ler conta como presente: o aviso de erro aparece na página."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False
    if path.suffix == ".json":
        try:
            return bool(json.loads(text))
        except ValueError:
            return True
    linhas = [l for l in text.splitlines() if l.strip()]
    return len(linhas) > (1 if path.suffix == ".csv" else 0)


# As abas que só aparecem com dados, na ordem do dashboard, e os arquivos de cada uma.
ABAS_OPCIONAIS = {
    "juizes": ["juizes-report.json"],
    "socratic": ["socratic-eval.json", "socratic-blind.csv", "socratic-human.json"],
    "rag": ["rag-report.json"],
    "bench": ["bench.json"],
    "tables": TABLE_FILES,
}


def abas_com_dados(root: Path) -> list[str]:
    """As abas opcionais que têm ao menos um arquivo com conteúdo em root."""
    return [aba for aba, arquivos in ABAS_OPCIONAIS.items() if any(_tem_conteudo(Path(root) / a) for a in arquivos)]


def sem_silver(texto: str) -> str:
    """Texto para a tela sem a palavra "silver" (nomes de execuções, linhas de log, avisos)."""
    return re.sub(r"(?i)[\s_-]*silver", "", str(texto))


def load_table(root: Path, rel: str) -> Optional[list[dict]]:
    errors: list[str] = []
    path = Path(root) / rel
    return _load_jsonl(path, errors) if rel.endswith(".jsonl") else _load_csv(path, errors)


def has_any_report(root: Path) -> bool:
    return any((Path(root) / name).is_file() for name in [*REPORT_FILES.values(), "labelled.jsonl"])


FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def safe_cell(value):
    """Texto que começa como fórmula vira texto na planilha (como safeCells no Go)."""
    if isinstance(value, str) and value.startswith(FORMULA_START):
        return "'" + value
    return value


def safe_csv(df):
    """Cópia do DataFrame com as células de texto protegidas para exportar em CSV."""
    return df.map(safe_cell) if hasattr(df, "map") else df.applymap(safe_cell)


def tabela_de_juizes(rep: Optional[dict]) -> list[dict]:
    """As linhas da aba Juízes (juizes-report.json de src/enem/compara_juizes.py); vazio sem o relatório."""
    if not rep or not rep.get("juizes"):
        return []
    pct = lambda v: None if v is None else round(100 * v)
    linhas = []
    for j in rep["juizes"]:
        dev, teste, ic = j.get("dev") or {}, j.get("teste") or {}, j.get("testRocAucIc") or [None, None]
        linhas.append({"juiz": j["juiz"], "local": bool(j.get("local")), "raciocinio": j.get("comRaciocinio", True),
                       "cv": j.get("cvRocAuc"), "teste": j.get("testRocAuc"), "icBaixo": ic[0], "icAlto": ic[1],
                       "aceitaDev": pct(dev.get("aceita")), "invalidasServidasDev": pct(dev.get("invalidasServidas")),
                       "invalidasSemFiltroDev": pct(dev.get("invalidasSemFiltro")),
                       "invalidasEntreRejeitadasDev": pct(dev.get("invalidasEntreRejeitadas")),
                       "aceitaTeste": pct(teste.get("aceita")), "invalidasServidasTeste": pct(teste.get("invalidasServidas"))})
    return sorted(linhas, key=lambda x: -(x["cv"] or 0))
